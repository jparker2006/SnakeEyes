"""The read-only projection an agent is allowed to see when choosing an action.

In Step 1 this wraps the live :class:`GameState` and exposes only whitelisted
accessors (never the deck order or the RNG). Step 2 will serialize a comparable
projection into the LLM prompt. Agents must treat everything here as read-only.
"""

from __future__ import annotations

from dataclasses import dataclass

from snake_eyes.agents.comms import Message, Pledge
from snake_eyes.data.static_model import BoardData
from snake_eyes.engine.events import Event
from snake_eyes.engine.phases import TurnPhase
from snake_eyes.engine.state import GameState, PendingTrade, PlayerState, PropertyState


@dataclass(frozen=True, slots=True)
class PlayerView:
    state: GameState  # read-only by convention; agents must not mutate it
    actor_id: int
    legal_types: frozenset[str]

    @property
    def board(self) -> BoardData:
        return self.state.board

    @property
    def phase(self) -> TurnPhase:
        return self.state.phase

    @property
    def me(self) -> PlayerState:
        return self.state.players[self.actor_id]

    @property
    def pot(self) -> int:
        return self.state.pot.amount

    @property
    def bank_houses(self) -> int:
        return self.state.bank.houses_remaining

    @property
    def bank_hotels(self) -> int:
        return self.state.bank.hotels_remaining

    @property
    def pending_buy_index(self) -> int | None:
        return self.state.pending_buy_index

    @property
    def pending_trade(self) -> PendingTrade | None:
        return self.state.pending_trade

    @property
    def dice(self) -> tuple[int, int] | None:
        return self.state.turn.dice

    def players(self) -> list[PlayerState]:
        return self.state.players

    def property_state(self, index: int) -> PropertyState:
        return self.state.properties[index]

    def owner_of(self, index: int) -> int | None:
        return self.state.owner_of(index)

    def properties_owned_by(self, pid: int) -> list[int]:
        return self.state.properties_owned_by(pid)

    def my_properties(self) -> list[int]:
        return self.state.properties_owned_by(self.actor_id)

    # --- Step 2 communication context (read-only) ---
    def inbox(self, n: int = 30) -> list[Message]:
        """The last ``n`` messages visible to me: all broadcasts + only my own DMs."""
        return self.state.comms.recent_visible(self.actor_id, n)

    def active_pledges(self) -> list[Pledge]:
        """Unexpired pledges I am party to (or public declarations)."""
        return self.state.pledges.visible_to(self.actor_id, self.state.round_number)

    def recent_events(self, n: int = 30) -> list[Event]:
        return self.state.event_log[-n:]
