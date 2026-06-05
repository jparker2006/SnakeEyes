"""End-to-end agent-layer checks: mock game, prompt privacy, and bot inertness."""

from __future__ import annotations

from snake_eyes.agents.heuristic_bot import HeuristicBot
from snake_eyes.agents.llm_agent import LLMAgent
from snake_eyes.agents.prompt import render_user_prompt
from snake_eyes.agents.providers.mock import MockProvider
from snake_eyes.agents.schema import MessageDraft, Visibility
from snake_eyes.agents.view import PlayerView
from snake_eyes.engine.events import EventType, canonical_log_hash
from snake_eyes.engine.game import Game
from snake_eyes.engine.phases import LEGAL_ACTIONS, TurnPhase

from tests.conftest import new_game

# Communication event types that must NEVER appear in a bot-only game.
_COMMS_EVENTS = {
    EventType.MESSAGE,
    EventType.PLEDGE_MADE,
    EventType.REASONING,
    EventType.TRADE_COUNTER,
}


def _mock_game(board, seed: int) -> Game:
    n = board.meta.players
    agents = [LLMAgent(f"m{i}", MockProvider(i), seat=i) for i in range(n)]
    game = Game(board, agents, seed=seed)
    game.run()
    return game


def test_mock_game_terminates_and_exercises_channels(board):
    game = _mock_game(board, seed=7)
    assert game.state.finished
    types = {e.type for e in game.state.event_log}
    assert EventType.MESSAGE in types
    assert EventType.PLEDGE_MADE in types
    assert EventType.REASONING in types
    # No agent should have fallen back or proposed anything illegal in a mock game.
    for agent in game.agents:
        assert isinstance(agent, LLMAgent)
        assert agent.fallbacks == 0
        assert agent.illegal_proposals == 0
        assert agent.malformed_replies == 0


def test_mock_game_is_reproducible(board):
    h1 = canonical_log_hash(_mock_game(board, seed=7).state.event_log)
    h2 = canonical_log_hash(_mock_game(board, seed=7).state.event_log)
    assert h1 == h2


def test_bot_only_game_emits_no_comms_events(board):
    # The whole Step 2 layer is inert for plain bots: a heuristic game must produce
    # none of the communication events, so its log (and hash) is unchanged.
    game = Game(board, [HeuristicBot(f"H{i}") for i in range(board.meta.players)], seed=42)
    game.run()
    assert not any(e.type in _COMMS_EVENTS for e in game.state.event_log)


def test_prompt_never_leaks_other_players_private_channels(board):
    game = new_game(board)
    state = game.state
    state.phase = TurnPhase.POST_ROLL
    # P1 broadcasts, DMs P2, and has private reasoning.
    state.comms.record(1, MessageDraft(Visibility.PUBLIC, None, "PUBLIC-HELLO"), 1)
    state.comms.record(1, MessageDraft(Visibility.DIRECT, 2, "SECRET-DM-TEXT"), 1)
    state.emit(EventType.MESSAGE, player=1, visibility="direct", to=2, text="SECRET-DM-TEXT")
    state.emit(EventType.REASONING, player=1, text="SECRET-REASONING-TEXT")

    legal = LEGAL_ACTIONS[TurnPhase.POST_ROLL]
    prompt0 = render_user_prompt(PlayerView(state, 0, legal))
    assert "PUBLIC-HELLO" in prompt0  # broadcasts are public
    assert "SECRET-DM-TEXT" not in prompt0  # P0 is not party to the DM
    assert "SECRET-REASONING-TEXT" not in prompt0  # nobody else sees reasoning

    # The recipient P2, however, does see the DM addressed to it.
    prompt2 = render_user_prompt(PlayerView(state, 2, legal))
    assert "SECRET-DM-TEXT" in prompt2
