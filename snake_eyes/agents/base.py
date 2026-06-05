"""The agent protocol. Every agent — bot now, LLM later — chooses a single
structured action given a read-only view. The engine handles validation, retries,
and fallback; agents never mutate state directly.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from snake_eyes.agents.view import PlayerView
from snake_eyes.engine.actions import Action


@runtime_checkable
class Agent(Protocol):
    name: str

    def choose_action(self, view: PlayerView) -> Action:
        """Return the action this agent wants to take for the current decision."""
        ...


# Side-channel convention (Step 2): an agent that also wants to talk, pledge, or
# record private reasoning sets ``last_decision`` to the full LLMDecision it
# settled on for the action it just returned. The engine drains it via
# ``getattr(agent, "last_decision", None)`` immediately after the action validates,
# then clears it. Plain bots never set the attribute, so for them this is a no-op
# and their games stay byte-identical. The attribute is intentionally *not* part of
# the Protocol so bots remain conformant without implementing it.
