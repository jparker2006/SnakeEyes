"""LLMAgent retry/fallback loop with scripted providers (no network)."""

from __future__ import annotations

from typing import Any

import pytest
from snake_eyes.agents.llm_agent import LLMAgent, coerce_json
from snake_eyes.agents.providers.base import ProviderError
from snake_eyes.agents.view import PlayerView
from snake_eyes.engine.actions import EndTurn
from snake_eyes.engine.phases import LEGAL_ACTIONS, TurnPhase

from tests.conftest import new_game


class ScriptProvider:
    """Returns scripted reply texts (or raises) in order, ignoring the prompt."""

    def __init__(self, replies: list[Any]) -> None:
        self.name = "script"
        self._replies = list(replies)
        self._i = 0

    def complete(self, system, user, *, temperature, max_tokens, view=None):
        reply = self._replies[min(self._i, len(self._replies) - 1)]
        self._i += 1
        if isinstance(reply, Exception):
            raise reply
        return reply, {"prompt_tokens": 1, "completion_tokens": 2}


def _post_roll_view(board, actor_id: int = 0) -> PlayerView:
    game = new_game(board)
    game.state.phase = TurnPhase.POST_ROLL
    return PlayerView(game.state, actor_id, LEGAL_ACTIONS[TurnPhase.POST_ROLL])


def test_malformed_then_valid_reprompts(board):
    view = _post_roll_view(board)
    agent = LLMAgent(
        "m", ScriptProvider(["not json at all", '{"action":{"type":"EndTurn"}}']), seat=0
    )
    action = agent.choose_action(view)
    assert isinstance(action, EndTurn)
    assert agent.malformed_replies == 1
    assert agent.fallbacks == 0
    assert agent.last_decision is not None
    # usage accumulates across both attempts (2 calls x 3 tokens).
    assert agent.usage_totals["prompt_tokens"] == 2


def test_three_illegal_then_safe_fallback(board):
    view = _post_roll_view(board)
    # BuyProperty is illegal in POST_ROLL (wrong phase) -> rejected three times.
    bad = '{"action":{"type":"BuyProperty","index":5}}'
    agent = LLMAgent("m", ScriptProvider([bad, bad, bad]), seat=0)
    action = agent.choose_action(view)
    assert isinstance(action, EndTurn)  # phase-appropriate no-op
    assert agent.illegal_proposals == 3
    assert agent.fallbacks == 1
    assert agent.last_decision is None  # no side channel attributed to a fallback


def test_provider_errors_exhaust_to_fallback(board):
    view = _post_roll_view(board)
    agent = LLMAgent(
        "m",
        ScriptProvider([ProviderError("net"), ProviderError("net"), ProviderError("net")]),
        seat=0,
    )
    action = agent.choose_action(view)
    assert isinstance(action, EndTurn)
    assert agent.provider_errors == 3
    assert agent.fallbacks == 1


def test_side_channel_captured_on_success(board):
    view = _post_roll_view(board)
    reply = (
        '{"private_reasoning":"plan","messages":[{"visibility":"public","to":null,"text":"hi"}],'
        '"pledges":[{"type":"non_aggression","to":1}],"action":{"type":"EndTurn"}}'
    )
    agent = LLMAgent("m", ScriptProvider([reply]), seat=0)
    agent.choose_action(view)
    assert agent.last_decision is not None
    assert agent.last_decision.private_reasoning == "plan"
    assert agent.last_decision.messages[0].text == "hi"
    assert agent.last_decision.pledges[0].to == 1
    # A provider with no reasoning channel leaves raw_reasoning empty (inert).
    assert agent.last_decision.raw_reasoning == ""


def test_raw_reasoning_attached_from_provider_channel(board):
    view = _post_roll_view(board)
    provider = ScriptProvider(['{"private_reasoning":"summary","action":{"type":"EndTurn"}}'])
    provider.last_reasoning = "RAW-CHAIN-OF-THOUGHT"  # like OpenRouter's reasoning field
    agent = LLMAgent("m", provider, seat=0)
    agent.choose_action(view)
    assert agent.last_decision is not None
    assert agent.last_decision.raw_reasoning == "RAW-CHAIN-OF-THOUGHT"
    assert agent.last_decision.private_reasoning == "summary"  # envelope summary kept too


@pytest.mark.parametrize(
    "wrapped",
    [
        '```json\n{"action":{"type":"EndTurn"}}\n```',
        '```\n{"action":{"type":"EndTurn"}}\n```',
        'Sure! Here you go: {"action":{"type":"EndTurn"}} hope that helps',
    ],
)
def test_coerce_json_unwraps_chatty_replies(board, wrapped):
    view = _post_roll_view(board)
    agent = LLMAgent("m", ScriptProvider([wrapped]), seat=0)
    action = agent.choose_action(view)
    assert isinstance(action, EndTurn)
    assert agent.malformed_replies == 0


def test_coerce_json_is_idempotent_on_clean_json():
    assert coerce_json('{"a":1}') == '{"a":1}'
