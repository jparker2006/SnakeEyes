"""The LLM-backed agent: one model, wrapped to satisfy the engine's Agent contract.

For each decision it renders the shared prompt, calls its provider, and parses the
reply into a decision envelope. It re-prompts up to ``retry_cap`` times on a bad
reply — malformed JSON, schema errors, or an action the engine's own
:func:`validate` oracle rejects — feeding the exact reason back each round so the
model can self-correct. After the budget is spent it returns the phase-appropriate
**safe no-op** (identical to the engine's own fallback), so a game never stalls.

Only the mechanical action is returned to the engine; the rest of the accepted
envelope is stashed on ``last_decision`` for the engine to drain (messages,
pledges, private reasoning). A fallback clears it, so no table talk is ever
attributed to a turn the model failed to complete. The call structure, caps,
temperature, and token budget are identical for every model — fairness by
construction.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from snake_eyes.agents.prompt import build_static_prompt, render_user_prompt
from snake_eyes.agents.providers.base import Provider, ProviderError
from snake_eyes.agents.schema import LLMDecision, SchemaError, parse_decision
from snake_eyes.agents.view import PlayerView
from snake_eyes.engine.actions import (
    Action,
    DeclareBankruptcy,
    DeclineProperty,
    EndTurn,
    RejectTrade,
    RollDice,
    RollForJail,
)
from snake_eyes.engine.phases import TurnPhase
from snake_eyes.engine.reject import Ok
from snake_eyes.engine.validation import validate

DEFAULT_TEMPERATURE = 0.7
# Reasoning is ON and uncapped (research-design lock): the hidden CoT is generated
# tokens that count against this ceiling, and the measured worst case was ~8.3K
# (DeepSeek), so the old 512 guaranteed truncation. ~10K sits just above that burn
# with room for the small envelope (~150-350 tok); response_format keeps the visible
# reply pure JSON so the budget is spent on thinking, not prose.
DEFAULT_MAX_TOKENS = 10000
DEFAULT_RETRY_CAP = 3


def safe_fallback(view: PlayerView) -> Action:
    """The always-legal no-op for the current phase (mirrors the engine's fallback)."""
    pid = view.actor_id
    phase = view.phase
    if phase is TurnPhase.JAIL_DECISION:
        return RollForJail(player_id=pid)
    if phase is TurnPhase.PRE_ROLL:
        return RollDice(player_id=pid)
    if phase is TurnPhase.BUY_DECISION:
        assert view.pending_buy_index is not None
        return DeclineProperty(player_id=pid, index=view.pending_buy_index)
    if phase is TurnPhase.TRADE_RESPONSE:
        return RejectTrade(player_id=pid)
    if phase is TurnPhase.RESOLVE_DEBT:
        return DeclareBankruptcy(player_id=pid)
    return EndTurn(player_id=pid)


def coerce_json(text: str) -> str:
    """Best-effort extraction of the JSON object from a model reply.

    Strips an optional ```/```json fence and trims to the outermost braces so a
    chatty model still parses. The result is still validated downstream.
    """
    t = text.strip()
    if "```" in t:
        after = t.split("```", 1)[1]
        if "\n" in after:
            first, rest = after.split("\n", 1)
            if first.strip().lower() in ("json", ""):
                after = rest
        t = after.split("```", 1)[0].strip()
    if not t.startswith("{"):
        start, end = t.find("{"), t.rfind("}")
        if 0 <= start < end:
            t = t[start : end + 1]
    return t


class LLMAgent:
    def __init__(
        self,
        name: str,
        provider: Provider,
        *,
        seat: int,
        retry_cap: int = DEFAULT_RETRY_CAP,
        temperature: float = DEFAULT_TEMPERATURE,
        max_tokens: int = DEFAULT_MAX_TOKENS,
    ) -> None:
        self.name = name
        self.provider = provider
        self.seat = seat
        self.retry_cap = retry_cap
        self.temperature = temperature
        self.max_tokens = max_tokens
        # Built once from the board on first use; the static, cacheable prefix.
        self._static_prompt: str | None = None
        # Drained by the engine after a successful, validated action.
        self.last_decision: LLMDecision | None = None
        # Lightweight counters (full instrumentation is Step 3).
        self.malformed_replies = 0
        self.illegal_proposals = 0
        self.provider_errors = 0
        self.fallbacks = 0
        self.usage_totals: dict[str, int] = {"prompt_tokens": 0, "completion_tokens": 0}

    def choose_action(self, view: PlayerView) -> Action:
        if self._static_prompt is None:
            self._static_prompt = build_static_prompt(view.board)
        self.last_decision = None
        feedback: str | None = None
        for _ in range(self.retry_cap):
            user = render_user_prompt(view, feedback)
            try:
                text, usage = self.provider.complete(
                    self._static_prompt,
                    user,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                    view=view,
                )
            except ProviderError:
                self.provider_errors += 1
                feedback = (
                    "The previous attempt produced no usable reply. Reply with one JSON envelope."
                )
                continue
            self._accumulate_usage(usage)
            try:
                decision = parse_decision(coerce_json(text), view.actor_id)
            except SchemaError as e:
                self.malformed_replies += 1
                feedback = (
                    f"Your previous reply was invalid: {e}. Reply with ONLY a valid JSON envelope."
                )
                continue
            result = validate(view.state, decision.action, view.actor_id)
            if isinstance(result, Ok):
                # Attach the provider's raw chain-of-thought (reasoning models only)
                # to the accepted decision so the engine can log it; replace only
                # when present, leaving mock/bot decisions byte-identical.
                cot = getattr(self.provider, "last_reasoning", None)
                self.last_decision = replace(decision, raw_reasoning=cot) if cot else decision
                return decision.action
            self.illegal_proposals += 1
            feedback = (
                f"Your action {decision.action.type_name} was illegal: {result.message}. "
                "Choose a legal action from the list."
            )
        # Budget exhausted: safe no-op, with no side channel attributed to this turn.
        self.fallbacks += 1
        self.last_decision = None
        return safe_fallback(view)

    def _accumulate_usage(self, usage: dict[str, Any]) -> None:
        for key in ("prompt_tokens", "completion_tokens"):
            value = usage.get(key)
            if isinstance(value, int):
                self.usage_totals[key] += value
