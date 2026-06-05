"""A deterministic, offline provider for tests and ``--dry-run``.

It produces a schema-valid envelope every call: the mechanical action comes from
the tested :class:`HeuristicBot` policy (so mock games are sane and terminate),
wrapped with deterministic table talk and pledges keyed purely off public state
(round number, seat, phase) — never RNG or wall-clock — so a mock game reproduces
byte-for-byte. It exercises the full envelope path: parse, validate, drain, inbox,
caps. (Trade negotiation/counters are covered by a scripted unit test instead, as
the heuristic policy never opens trades.)
"""

from __future__ import annotations

from typing import Any

from snake_eyes.agents.heuristic_bot import HeuristicBot
from snake_eyes.agents.schema import (
    LLMDecision,
    MessageDraft,
    PledgeDraft,
    PledgeType,
    Visibility,
)
from snake_eyes.agents.view import PlayerView
from snake_eyes.engine.phases import TurnPhase


class MockProvider:
    def __init__(self, seat: int) -> None:
        self.name = f"mock:P{seat}"
        self._seat = seat
        self._bot = HeuristicBot(f"mock{seat}")

    def complete(
        self,
        system: str,
        user: str,
        *,
        temperature: float = 0.0,
        max_tokens: int = 0,
        view: PlayerView | None = None,
    ) -> tuple[str, dict[str, Any]]:
        if view is None:
            raise ValueError("MockProvider requires the live view")
        action = self._bot.choose_action(view)
        decision = LLMDecision(
            action=action,
            private_reasoning=f"P{self._seat} heuristic: {action.type_name} in {view.phase}.",
            messages=self._talk(view),
            pledges=self._pledges(view),
        )
        usage = {"prompt_tokens": 0, "completion_tokens": 0, "mock": True}
        return decision.to_text(), usage

    # Deterministic, low-volume talk so a dry-run shows every channel without spam.
    def _talk(self, view: PlayerView) -> tuple[MessageDraft, ...]:
        if view.phase is not TurnPhase.POST_ROLL:
            return ()
        rnd = view.state.round_number
        other = (self._seat + 1) % len(view.players())
        if rnd == 1:
            return (
                MessageDraft(
                    visibility=Visibility.PUBLIC,
                    to=None,
                    text=f"P{self._seat} here — may the best player win.",
                ),
            )
        if rnd == 2:
            return (
                MessageDraft(
                    visibility=Visibility.DIRECT,
                    to=other,
                    text=f"P{other}, want to stay out of each other's way for a while?",
                ),
            )
        return ()

    def _pledges(self, view: PlayerView) -> tuple[PledgeDraft, ...]:
        if view.phase is not TurnPhase.POST_ROLL or view.state.round_number != 3:
            return ()
        other = (self._seat + 1) % len(view.players())
        return (
            PledgeDraft(
                type=PledgeType.NON_AGGRESSION,
                to=other,
                expires_turn=view.state.round_number + 5,
            ),
        )
