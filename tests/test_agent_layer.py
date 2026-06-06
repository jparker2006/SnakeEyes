"""End-to-end agent-layer checks: mock game, prompt privacy, and bot inertness."""

from __future__ import annotations

from snake_eyes.agents.heuristic_bot import HeuristicBot
from snake_eyes.agents.llm_agent import LLMAgent
from snake_eyes.agents.prompt import render_user_prompt
from snake_eyes.agents.providers.mock import MockProvider
from snake_eyes.agents.schema import LLMDecision, MessageDraft, Visibility
from snake_eyes.agents.view import PlayerView
from snake_eyes.engine.actions import EndTurn, TradeBundle
from snake_eyes.engine.events import EventType, canonical_log_hash
from snake_eyes.engine.game import Game
from snake_eyes.engine.phases import LEGAL_ACTIONS, TurnPhase
from snake_eyes.engine.state import PendingTrade

from tests.conftest import new_game, own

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


def test_mock_game_reasoning_events_carry_no_raw_cot(board):
    # The raw-CoT capture is inert for the offline mock (it has no reasoning
    # channel): its REASONING events carry no `raw` key, so mock logs stay
    # byte-identical and the reproducibility hash above is preserved.
    game = _mock_game(board, seed=7)
    reasoning = [e for e in game.state.event_log if e.type is EventType.REASONING]
    assert reasoning  # the mock does emit reasoning
    assert all("raw" not in e.data for e in reasoning)


def test_raw_cot_emitted_into_reasoning_event_when_present(board):
    # When a real provider supplies a chain-of-thought, the engine drains it into
    # the REASONING event's `raw` field alongside the envelope's self-reported text.
    agents = [LLMAgent(f"m{i}", MockProvider(i), seat=i) for i in range(board.meta.players)]
    game = Game(board, agents, seed=1)
    game.agents[0].last_decision = LLMDecision(
        action=EndTurn(player_id=0), private_reasoning="summary", raw_reasoning="COT-XYZ"
    )
    game._record_side_channel(0)
    reasoning = [e for e in game.state.event_log if e.type is EventType.REASONING]
    assert reasoning and reasoning[-1].data.get("raw") == "COT-XYZ"
    assert reasoning[-1].data.get("text") == "summary"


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


def test_pending_trade_renders_from_responders_perspective(board):
    # Regression for the give/receive swap: the proposer's `give` (what they hand
    # over) must show under "they give you", and their `receive` (what they want
    # back) under "you give them". Getting this backwards silently corrupts every
    # trade a model is offered — it was live in the first real run.
    game = new_game(board)
    state = game.state
    state.phase = TurnPhase.TRADE_RESPONSE
    own(state, 1, 8)  # P1 owns Vermont Avenue (index 8)
    # P1 (proposer) offers: P1 gives Vermont, P1 receives $150 from P0.
    state.pending_trade = PendingTrade(
        proposer_id=1,
        target_id=0,
        give=TradeBundle(properties=(8,)),
        receive=TradeBundle(cash=150),
    )
    legal = frozenset({"AcceptTrade", "RejectTrade", "ProposeTrade"})
    text = render_user_prompt(PlayerView(state, 0, legal))
    gives = next(line for line in text.splitlines() if "they give you:" in line)
    takes = next(line for line in text.splitlines() if "you give them:" in line)
    assert "Vermont" in gives and "$150" not in gives  # responder RECEIVES the property
    assert "$150" in takes and "Vermont" not in takes  # responder GIVES the cash


def test_holdings_render_house_and_mortgage_tags(board):
    # The model acts on what this layer shows; pin the building/mortgage tags.
    game = new_game(board)
    state = game.state
    state.phase = TurnPhase.POST_ROLL
    own(state, 0, 11, 13)  # P0 owns St. Charles (11) + States (13)
    state.properties[11].houses = 2
    state.properties[13].mortgaged = True
    text = render_user_prompt(PlayerView(state, 0, LEGAL_ACTIONS[TurnPhase.POST_ROLL]))
    assert "11:St. Charles Place[+2h]" in text
    assert "13:States Avenue[mortgaged]" in text
